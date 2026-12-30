# SPDX-License-Identifier: Apache-2.0
"""Shared SGLang synthesis model for VoxCPM checkpoints."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.runtime_context import get_schedule
from torch import nn
from transformers import PretrainedConfig

from sglang_omni.models.voxcpm_common.core import VoxCPMCore, VoxCPMVersion
from sglang_omni.models.voxcpm_common.weights import (
    load_audiovae_checkpoint,
    load_audiovae_from_model_path,
    load_voxcpm_weights,
)
from sglang_omni.vendor.sglang.core import ForwardBatch


def max_requests() -> int:
    return int(get_schedule().max_running_requests)


class VoxCPMModelBase(nn.Module):
    version: VoxCPMVersion

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        timesteps = int(getattr(config, "inference_timesteps", 10))
        self.model = VoxCPMCore(
            config,
            version=self.version,
            inference_timesteps=timesteps,
            max_requests=max_requests(),
            quant_config=quant_config,
            prefix=prefix,
        )
        self.config = config

    def get_input_embeddings(self) -> nn.Module:
        return self.model.base_lm.embed_tokens

    def acquire(self, rid: str) -> int:
        return self.model.acquire(rid)

    acquire_row = acquire

    def reset(self, rid: str) -> None:
        self.model.reset(rid)

    reset_request = reset
    release_row = reset

    def row_for(self, rid: str) -> int | None:
        return self.model.row_for(rid)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        *,
        feat: torch.Tensor | None = None,
        feat_mask: torch.Tensor | None = None,
        row_ids: torch.Tensor | None = None,
    ) -> LogitsProcessorOutput:
        hidden_states = self.model.forward_backbone(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            feat=feat,
            feat_mask=feat_mask,
            row_ids=row_ids,
        )
        return LogitsProcessorOutput(
            next_token_logits=hidden_states.new_empty((hidden_states.shape[0], 1)),
            hidden_states=hidden_states,
        )

    @torch.no_grad()
    def generate_batch(
        self,
        hidden_states: torch.Tensor,
        rows: torch.Tensor,
        *,
        temperature: torch.Tensor | None = None,
        cfg_value: torch.Tensor | None = None,
        z_noise: torch.Tensor | None = None,
        inference_timesteps: torch.Tensor | None = None,
        decode_vae: bool = False,
    ) -> dict[str, torch.Tensor]:
        return self.model.generate_batch(
            hidden_states,
            rows,
            temperature=temperature,
            cfg_value=cfg_value,
            z_noise=z_noise,
            inference_timesteps=inference_timesteps,
            decode_vae=decode_vae,
        )

    def init_diffusion_graphs(
        self,
        batch_sizes: list[int],
        additional_step_counts: Sequence[int] | None = None,
    ) -> None:
        self.model.init_diffusion_graphs(
            batch_sizes, additional_step_counts=additional_step_counts
        )

    @property
    def diffusion_graph_max_bs(self) -> int:
        return self.model.diffusion_graph_max_bs

    def generate_batch_graphed(
        self,
        hidden_states: torch.Tensor,
        rows: torch.Tensor,
        *,
        temperature: torch.Tensor,
        cfg_value: torch.Tensor,
        z_noise: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return self.model.generate_batch_graphed(
            hidden_states,
            rows,
            temperature=temperature,
            cfg_value=cfg_value,
            z_noise=z_noise,
        )

    def attach_vae(self, vae: nn.Module) -> None:
        self.model.attach_vae(vae)

    def load_audiovae(
        self,
        vae_or_model_path: nn.Module | str,
        model_path: str | None = None,
        *,
        strict: bool = True,
    ) -> nn.Module:
        if isinstance(vae_or_model_path, nn.Module):
            if model_path is None:
                raise ValueError("model_path is required when passing a VAE instance")
            else:
                pass
            vae = load_audiovae_checkpoint(vae_or_model_path, model_path, strict=strict)
        else:
            if model_path is not None:
                raise ValueError("pass either a model path or (vae, model_path)")
            else:
                pass
            vae = load_audiovae_from_model_path(
                self.config,
                vae_or_model_path,
                version=self.version,
                strict=strict,
            )
        device = next(self.model.parameters()).device
        vae.to(device=device, dtype=torch.float32)
        self.attach_vae(vae)
        return vae

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_voxcpm_weights(self, weights)
