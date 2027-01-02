# SPDX-License-Identifier: Apache-2.0
"""Fused SherryOmni FastConformer and paired-frame speech projector."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2EncoderConfig,
)
from sglang_omni.models.cohere_asr_v2.encoder import (
    CohereAsrV2Encoder,
    encoder_output_lengths,
)

_KEY_MAP = {
    "encoder.subsampler.layers.": "encoder.pre_encode.conv.",
    "encoder.subsampler.linear.": "encoder.pre_encode.out.",
    "encoder.out_norm.": "encoder.final_norm.",
    ".self_attn.q_proj.": ".self_attn.linear_q.",
    ".self_attn.k_proj.": ".self_attn.linear_k.",
    ".self_attn.v_proj.": ".self_attn.linear_v.",
    ".self_attn.o_proj.": ".self_attn.linear_out.",
    ".conv.norm.": ".conv.batch_norm.",
    "projector.project.": "project.",
}


class SherryAudioEncoder(nn.Module):
    """Encode mel rows without crossing utterance boundaries."""

    def __init__(self, config: dict):
        super().__init__()
        if config.get("acoustic_adapter_rank") != 0:
            raise ValueError("SherryOmni requires a fused acoustic snapshot")
        else:
            pass
        acoustic = CohereAsrV2EncoderConfig(**config["acoustic_config"])
        self.encoder = CohereAsrV2Encoder(acoustic)
        width = 2 * acoustic.hidden_size
        inner = config.get("projector_hidden_size", 1536)
        output = config["thinker_config"]["hidden_size"]
        self.scale = config.get("projector_scale", 0.0115)
        self.project = nn.ModuleList(
            [
                nn.RMSNorm(width, eps=1e-6, dtype=torch.float32),
                nn.Linear(width, 2 * inner, bias=False, dtype=torch.float32),
                nn.RMSNorm(inner, eps=1e-6, dtype=torch.float32),
                nn.Linear(inner, output, bias=False, dtype=torch.float32),
                nn.RMSNorm(output, eps=1e-6, dtype=torch.float32),
            ]
        )

    @classmethod
    def from_snapshot(cls, directory: Path, device: torch.device):
        model = cls(json.loads((directory / "config.json").read_text()))
        weights = {}
        for key, tensor in load_file(directory / "acoustic.safetensors").items():
            for source, target in _KEY_MAP.items():
                if source in key:
                    key = key.replace(source, target)
                    break
                else:
                    pass
            if key in weights:
                raise ValueError(f"Duplicate acoustic tensor: {key}")
            else:
                pass
            weights[key] = tensor
        model.encoder.bfloat16()
        model.load_state_dict(weights, strict=True)
        return model.eval().to(device)

    def forward(
        self, features: torch.Tensor, mel_lengths: torch.Tensor
    ) -> list[torch.Tensor]:
        if (
            features.ndim != 3
            or mel_lengths.shape != (features.size(0),)
            or mel_lengths.dtype not in (torch.int32, torch.int64)
            or ((mel_lengths <= 0) | (mel_lengths > features.size(1))).any()
        ):
            raise ValueError("Invalid mel lengths for SherryOmni batch")
        else:
            pass
        counts = encoder_output_lengths(self.encoder.config, mel_lengths).tolist()
        features = features.to(self.encoder.final_norm.weight)
        encoded = self.encoder(features, mel_lengths.to(features.device))
        norm, up, mid, down, out = self.project
        clips = []
        for row, count in zip(encoded, counts, strict=True):
            frames = F.pad(row[:count].float(), (0, 0, 0, count % 2))
            pairs = frames.reshape(len(frames) // 2, -1)
            gate, value = up(norm(pairs)).chunk(2, dim=-1)
            clips.append(out(down(mid(F.silu(gate) * value))) * self.scale)
        return clips
