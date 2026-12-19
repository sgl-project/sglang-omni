# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Aratako. Adapted from Irodori-TTS; see LICENSE for the MIT notice.
"""Inference modules for the v4.1 rectified-flow and MeanFlow checkpoints."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from sglang_omni.models.irodori_tts.checkpoint import ModelConfig, read_header
from sglang_omni.models.irodori_tts.layers import (
    ROPE_THETA,
    Attention,
    DiffusionBlock,
    RMSNorm,
    SwiGLU,
    rotary_frequencies,
)
from sglang_omni.utils.json import JsonValue

SPEAKER_LATENT_SCALE: float = 6.0
TIMESTEP_SCALE: float = 1000.0


class Projector(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, model_config: ModelConfig
    ) -> None:
        super().__init__()
        hidden_dim = round(output_dim * model_config.pretrained_projector_hidden_ratio)
        self.projector = nn.Linear(input_dim, output_dim)
        self.residual_norm = RMSNorm(input_dim, model_config.norm_eps)
        self.residual_up = nn.Linear(input_dim, hidden_dim)
        self.residual_down = nn.Linear(hidden_dim, output_dim)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.projector(hidden_states) + self.residual_down(
            F.silu(self.residual_up(self.residual_norm(hidden_states)))
        )


class SpeakerBlock(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        speaker_dim = model_config.speaker_dim
        self.attention_norm = RMSNorm(speaker_dim, model_config.norm_eps)
        self.attention = Attention(
            speaker_dim, model_config.speaker_heads, model_config.norm_eps
        )
        self.mlp_norm = RMSNorm(speaker_dim, model_config.norm_eps)
        self.mlp = SwiGLU(
            speaker_dim, int(speaker_dim * model_config.speaker_mlp_ratio)
        )

    def forward(self, hidden_states: Tensor, frequencies: Tensor) -> Tensor:
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states), frequencies
        )
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class SpeakerEncoder(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.patch_size = model_config.speaker_patch_size
        self.head_dim = model_config.speaker_dim // model_config.speaker_heads
        self.in_proj = nn.Linear(
            model_config.latent_dim * self.patch_size, model_config.speaker_dim
        )
        self.blocks = nn.ModuleList(
            SpeakerBlock(model_config) for _ in range(model_config.speaker_layers)
        )

    def forward(self, reference_latents: Tensor) -> Tensor:
        patch_count = reference_latents.shape[1] // self.patch_size
        if patch_count == 0:
            raise ValueError(
                "Irodori-TTS request: reference audio is too short for a speaker patch"
            )
        else:
            pass
        hidden_states = (
            self.in_proj(
                reference_latents[:, : patch_count * self.patch_size].reshape(
                    1, patch_count, -1
                )
            )
            / SPEAKER_LATENT_SCALE
        )
        frequencies = rotary_frequencies(
            self.head_dim, patch_count, hidden_states.device
        )
        for block in self.blocks:
            hidden_states = block(hidden_states, frequencies)
        return hidden_states


class DurationBlock(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = model_config.duration_hidden_dim
        self.norm = RMSNorm(hidden_dim, model_config.norm_eps)
        self.mlp = SwiGLU(hidden_dim, hidden_dim)
        self.modulation = nn.Linear(model_config.speaker_dim, hidden_dim * 3)
        self.caption_modulation = nn.Linear(model_config.caption_dim, hidden_dim * 3)

    def forward(
        self, hidden_states: Tensor, speaker_state: Tensor, caption_state: Tensor
    ) -> Tensor:
        modulation = self.modulation(speaker_state) + self.caption_modulation(
            caption_state
        )
        shift, scale, gate = modulation.chunk(3, dim=-1)
        return hidden_states + gate.tanh() * self.mlp(
            self.norm(hidden_states) * (1.0 + scale) + shift
        )


class DurationPredictor(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.null_speaker = nn.Parameter(torch.zeros(model_config.speaker_dim))
        self.null_caption = nn.Parameter(torch.zeros(model_config.caption_dim))
        hidden_dim = model_config.duration_hidden_dim
        self.token_input_proj = nn.Linear(model_config.text_dim, hidden_dim)
        self.token_blocks = nn.ModuleList(
            DurationBlock(model_config) for _ in range(model_config.duration_layers)
        )
        self.token_out_norm = RMSNorm(hidden_dim, model_config.norm_eps)
        self.token_out_proj = nn.Linear(hidden_dim, 1)

    def forward(self, condition_states: dict[str, Tensor]) -> Tensor:
        speaker_state = (
            condition_states["speaker"][:, :1]
            if "speaker" in condition_states
            else self.null_speaker
        )
        caption_state = (
            condition_states["caption"].mean(dim=1, keepdim=True)
            if "caption" in condition_states
            else self.null_caption
        )
        speaker_state = F.silu(speaker_state)
        caption_state = F.silu(caption_state)
        hidden_states = self.token_input_proj(condition_states["text"])
        for block in self.token_blocks:
            hidden_states = block(hidden_states, speaker_state, caption_state)
        return (
            F.softplus(self.token_out_proj(self.token_out_norm(hidden_states)).float())
            .sum(dim=1)
            .log1p()
        )


class IrodoriModel(nn.Module):
    def __init__(
        self, model_config: ModelConfig, encoder_config: dict[str, JsonValue]
    ) -> None:
        super().__init__()
        self.model_config = model_config
        backbone_config_dict = dict(encoder_config)
        model_type = backbone_config_dict.pop("model_type")
        assert isinstance(model_type, str)
        backbone_config = AutoConfig.for_model(model_type, **backbone_config_dict)
        self.pretrained_text_backbone = nn.Module()
        self.pretrained_text_backbone.backbone = AutoModel.from_config(
            backbone_config, trust_remote_code=False
        )
        self.text_encoder = Projector(
            backbone_config.hidden_size, model_config.text_dim, model_config
        )
        self.caption_encoder = Projector(
            backbone_config.hidden_size, model_config.caption_dim, model_config
        )
        self.speaker_encoder = SpeakerEncoder(model_config)
        self.text_norm = RMSNorm(model_config.text_dim, model_config.norm_eps)
        self.caption_norm = RMSNorm(model_config.caption_dim, model_config.norm_eps)
        self.speaker_norm = RMSNorm(model_config.speaker_dim, model_config.norm_eps)
        self.duration_predictor = DurationPredictor(model_config)

        def build_time_projection() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(
                    model_config.timestep_embed_dim, model_config.model_dim, bias=False
                ),
                nn.SiLU(),
                nn.Linear(model_config.model_dim, model_config.model_dim, bias=False),
                nn.SiLU(),
                nn.Linear(
                    model_config.model_dim, model_config.model_dim * 3, bias=False
                ),
            )

        self.cond_module = build_time_projection()
        self.delta_cond_module = (
            build_time_projection()
            if model_config.flow_parameterization == "meanflow"
            else None
        )
        self.in_proj = nn.Linear(model_config.latent_dim, model_config.model_dim)
        self.blocks = nn.ModuleList(
            DiffusionBlock(model_config) for _ in range(model_config.num_layers)
        )
        self.out_norm = RMSNorm(model_config.model_dim, model_config.norm_eps)
        self.out_proj = nn.Linear(model_config.model_dim, model_config.latent_dim)

    @classmethod
    def load(cls, directory: Path, device: torch.device) -> "IrodoriModel":
        model_config, encoder_config = read_header(directory)
        with init_empty_weights(include_buffers=False):
            model = cls(model_config, encoder_config)
        state = load_file(directory / "model.safetensors")
        if any(tensor.dtype != torch.float32 for tensor in state.values()):
            raise ValueError("Irodori-TTS requires unquantized float32 weights")
        else:
            model.load_state_dict(state, strict=True, assign=True)
        return model.eval().to(device)

    def language_condition(
        self, token_ids: list[int], projector: Projector, norm: RMSNorm
    ) -> Tensor:
        token_tensor = torch.tensor(
            [token_ids], device=self.in_proj.weight.device, dtype=torch.long
        )
        hidden_states = self.pretrained_text_backbone.backbone(
            input_ids=token_tensor,
            attention_mask=torch.ones_like(token_tensor, dtype=torch.bool),
        ).last_hidden_state
        return norm(projector(hidden_states))

    def encode(
        self,
        text_token_ids: list[int],
        caption_token_ids: list[int],
        reference_latents: Tensor | None,
    ) -> dict[str, Tensor]:
        condition_states = {
            "text": self.language_condition(
                text_token_ids, self.text_encoder, self.text_norm
            )
        }
        if reference_latents is not None:
            speaker_states = self.speaker_norm(self.speaker_encoder(reference_latents))
            condition_states["speaker"] = torch.cat(
                (speaker_states.mean(dim=1, keepdim=True), speaker_states), dim=1
            )
        else:
            pass
        if caption_token_ids:
            condition_states["caption"] = self.language_condition(
                caption_token_ids, self.caption_encoder, self.caption_norm
            )
        else:
            pass
        return condition_states

    def time_embedding(self, timesteps: Tensor) -> Tensor:
        half_dim = self.model_config.timestep_embed_dim // 2
        frequencies = TIMESTEP_SCALE * torch.exp(
            -torch.log(timesteps.new_tensor(ROPE_THETA))
            * torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
            / half_dim
        )
        angles = timesteps[:, None] * frequencies
        return torch.cat((angles.cos(), angles.sin()), dim=-1)

    def forward(
        self,
        latent: Tensor,
        timestep_modulation: Tensor,
        frequencies: Tensor,
        context_cache: list[tuple[Tensor, Tensor]],
        attention_mask: Tensor | None,
    ) -> Tensor:
        hidden_states = self.in_proj(latent)
        for block, context in zip(self.blocks, context_cache, strict=True):
            hidden_states = block(
                hidden_states,
                timestep_modulation,
                frequencies,
                context,
                attention_mask,
            )
        return self.out_proj(self.out_norm(hidden_states))
