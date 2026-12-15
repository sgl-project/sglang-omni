# SPDX-License-Identifier: Apache-2.0
"""User-channel fusion and causal audio yield heads for AmphionLive-1.0."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from sglang_omni.models.amphionlive.audio_yield import CausalAudioYieldHead
from sglang_omni.models.amphionlive.spec import (
    SUPPORTED_YIELD_READOUT_MODES,
    AmphionLiveSpec,
    YieldAudioSpec,
    YieldReadoutMode,
)
from sglang_omni.models.amphionlive.user_fusion import AudioProjector, UserChannelFusion

CONTROL_SLOTS = 5
YIELD_CONTROL_SLOT = 0


def validate_null_logit_penalty(penalty_value: float) -> float:
    """Validate that the auxiliary null-readout logit penalty is finite and nonnegative."""
    penalty = float(penalty_value)
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError("yield_null_logit_penalty must be finite and nonnegative")
    else:
        return penalty


@dataclass(frozen=True, kw_only=True)
class BatchedYieldReadoutResult:
    """Outputs from one batched multi-session state-aware yield-head evaluation."""

    selected_logits: torch.Tensor
    audio_histories: list[torch.Tensor | None]
    real_logits: torch.Tensor
    null_logits: torch.Tensor | None


class DuplexHeads(nn.Module):
    """Container matching duplex_heads.safetensors keys for Thinker Stage 1."""

    def __init__(
        self,
        *,
        hidden_size: int,
        encoder_dim: int,
        fusion_dim: int,
        fusion_window_frames: int,
        open_user_norm: bool,
        yield_audio: YieldAudioSpec | None,
    ) -> None:
        super().__init__()
        self.audio_proj: AudioProjector = AudioProjector(encoder_dim, hidden_size)
        self.fusion: UserChannelFusion = UserChannelFusion(
            hidden_size,
            dim=fusion_dim,
            window_frames=fusion_window_frames,
            open_user_norm=open_user_norm,
        )
        self.control_embedding: nn.Embedding = nn.Embedding(CONTROL_SLOTS, hidden_size)
        self.control_head: nn.Linear = nn.Linear(hidden_size, CONTROL_SLOTS)
        self.audio_yield_head: CausalAudioYieldHead | None
        if yield_audio is not None:
            if yield_audio.audio_dim != encoder_dim:
                raise ValueError(
                    "yield audio_dim must match encoder_dim: "
                    f"{yield_audio.audio_dim} != {encoder_dim}"
                )
            else:
                pass
            self.audio_yield_head = CausalAudioYieldHead(
                hidden_size,
                encoder_dim,
                dim=yield_audio.dim,
                window_frames=yield_audio.window_frames,
                num_layers=yield_audio.num_layers,
                num_heads=yield_audio.num_heads,
                ffn_mult=yield_audio.ffn_mult,
                banded=yield_audio.banded,
                null_hidden=yield_audio.null_hidden,
            )
        else:
            self.audio_yield_head = None

    @classmethod
    def from_spec(
        cls,
        spec: AmphionLiveSpec,
        *,
        device: torch.device | str = "cpu",
        weights_path: Path | None = None,
    ) -> DuplexHeads:
        """Instantiate DuplexHeads from AmphionLiveSpec and load duplex_heads.safetensors."""
        resolved_weights = (
            spec.duplex_heads_path if weights_path is None else Path(weights_path)
        )
        if not resolved_weights.is_file():
            raise FileNotFoundError(
                f"Duplex heads weights not found at {resolved_weights}"
            )
        else:
            pass
        module = cls(
            hidden_size=spec.hidden_size,
            encoder_dim=spec.encoder_dim,
            fusion_dim=spec.fusion_dim,
            fusion_window_frames=spec.fusion_window_frames,
            open_user_norm=spec.open_user_norm,
            yield_audio=spec.yield_audio,
        )
        state_dict = load_file(str(resolved_weights), device="cpu")
        module.load_state_dict(state_dict, strict=True)
        module.to(device=device)
        module.eval()
        return module

    def project_user(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        """Project raw 1024-dim encoder frames into Thinker embedding space."""
        projector_weight = self.audio_proj.norm.weight
        aligned_frames = encoder_frames.to(
            device=projector_weight.device, dtype=projector_weight.dtype
        )
        return self.audio_proj(aligned_frames)

    def yield_control_embedding(self, dtype: torch.dtype) -> torch.Tensor:
        """Return the learned control embedding fed on the slot after a yield."""
        return self.control_embedding.weight[YIELD_CONTROL_SLOT].to(dtype=dtype)

    def apply_null_hidden(
        self,
        hidden_states: torch.Tensor,
        drop_hidden_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.audio_yield_head is None or self.audio_yield_head.null_hidden is None:
            raise ValueError(
                "dropping Thinker hidden states requires a yield head with null_hidden"
            )
        else:
            null_vector = self.audio_yield_head.null_hidden.to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )
            return torch.where(
                drop_hidden_mask.to(hidden_states.device)[..., None],
                null_vector,
                hidden_states,
            )

    def score_legacy_and_residual(
        self,
        hidden_states: torch.Tensor,
        audio_context: torch.Tensor | None,
        squeeze_dims: int,
    ) -> torch.Tensor:
        legacy_logits = self.control_head(
            hidden_states.to(self.control_head.weight.dtype)
        )[..., YIELD_CONTROL_SLOT]
        if self.audio_yield_head is None or audio_context is None:
            return legacy_logits
        else:
            expanded_hidden = hidden_states
            for _ in range(squeeze_dims):
                expanded_hidden = expanded_hidden.unsqueeze(0)
            residual_logits = self.audio_yield_head.score_audio_context(
                expanded_hidden, audio_context
            )
            for _ in range(squeeze_dims):
                residual_logits = residual_logits.squeeze(0)
            return legacy_logits.float() + residual_logits.float()

    def readout_yield_logits_batched(
        self,
        hidden_states: torch.Tensor,
        encoder_frames: torch.Tensor,
        *,
        audio_histories: list[torch.Tensor | None],
        text_frames: list[bool],
        readouts: list[YieldReadoutMode],
        null_logit_penalties: list[float],
    ) -> BatchedYieldReadoutResult:
        """Evaluate state-aware yield logits for a batch of active sessions in one pass."""
        if hidden_states.ndim != 2 or encoder_frames.ndim != 2:
            raise ValueError(
                "batched yield readout expects 2D [B, H] hidden states and [B, D] encoder frames"
            )
        else:
            pass
        batch_size = int(hidden_states.shape[0])
        if (
            int(encoder_frames.shape[0]) != batch_size
            or len(text_frames) != batch_size
            or len(audio_histories) != batch_size
            or len(readouts) != batch_size
            or len(null_logit_penalties) != batch_size
        ):
            raise ValueError("batched yield readout inputs must share batch size")
        else:
            pass
        for readout in readouts:
            if readout not in SUPPORTED_YIELD_READOUT_MODES:
                raise ValueError(
                    f"yield readout must be one of {SUPPORTED_YIELD_READOUT_MODES}, got {readout!r}"
                )
            else:
                pass
        validated_penalties = [
            validate_null_logit_penalty(penalty) for penalty in null_logit_penalties
        ]

        if self.audio_yield_head is None:
            real_logits = self.control_head(
                hidden_states.to(self.control_head.weight.dtype)
            )[..., YIELD_CONTROL_SLOT]
            return BatchedYieldReadoutResult(
                selected_logits=real_logits,
                audio_histories=[None] * batch_size,
                real_logits=real_logits,
                null_logits=None,
            )
        else:
            audio_context, updated_histories = (
                self.audio_yield_head.encode_audio_batched_histories(
                    encoder_frames.unsqueeze(1), audio_histories
                )
            )
            real_logits = self.score_legacy_and_residual(
                hidden_states.unsqueeze(1), audio_context, squeeze_dims=0
            ).squeeze(1)
            any_non_real = any(mode != "real" for mode in readouts)
            if not any_non_real or not any(text_frames):
                return BatchedYieldReadoutResult(
                    selected_logits=real_logits,
                    audio_histories=list(updated_histories),
                    real_logits=real_logits,
                    null_logits=None,
                )
            else:
                null_hidden_states = self.apply_null_hidden(
                    hidden_states,
                    torch.tensor(text_frames, device=hidden_states.device),
                )
                null_logits = self.score_legacy_and_residual(
                    null_hidden_states.unsqueeze(1), audio_context, squeeze_dims=0
                ).squeeze(1)
                if all(mode == "null" for mode in readouts):
                    selected_logits = null_logits
                else:
                    penalized_logits = null_logits.float()
                    if any(validated_penalties):
                        penalized_logits = penalized_logits - torch.tensor(
                            validated_penalties,
                            dtype=torch.float32,
                            device=real_logits.device,
                        )
                    else:
                        pass
                    either_logits = torch.maximum(real_logits.float(), penalized_logits)
                    if all(mode == "either" for mode in readouts):
                        selected_logits = either_logits
                    else:
                        mode_real_mask = torch.tensor(
                            [mode == "real" for mode in readouts],
                            dtype=torch.bool,
                            device=real_logits.device,
                        )
                        mode_null_mask = torch.tensor(
                            [mode == "null" for mode in readouts],
                            dtype=torch.bool,
                            device=real_logits.device,
                        )
                        selected_logits = torch.where(
                            mode_real_mask,
                            real_logits.float(),
                            torch.where(
                                mode_null_mask, null_logits.float(), either_logits
                            ),
                        )
                return BatchedYieldReadoutResult(
                    selected_logits=selected_logits,
                    audio_histories=list(updated_histories),
                    real_logits=real_logits,
                    null_logits=null_logits,
                )


__all__ = [
    "CONTROL_SLOTS",
    "YIELD_CONTROL_SLOT",
    "BatchedYieldReadoutResult",
    "DuplexHeads",
    "validate_null_logit_penalty",
]
