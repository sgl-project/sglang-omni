# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Inference recipe adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
"""The decoders of the body motion RVQ-VAE and of the face VQ-VAE; their encoders are never run at inference."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Note (Junnan Li): rvqvae/opt.txt of the checkpoint.
BODY_FEATURES = 153
CODE_DIM = 512
NUM_CODES = 512
NUM_QUANTIZERS = 4
DECODER_WIDTH = 2 * 512
RESNET_DEPTH = 3
DILATION_GROWTH_RATE = 3
UPSAMPLING_LAYERS = 1
CNN_DEPTH = 3
# Note (Junnan Li): The face codec's construction arguments in the release's loader.
FACE_CODE_DIM = 512
FACE_NUM_CODES = 2048
FACE_FEATURES = 102
FACE_AUDIO_FEATURES = 768
FACE_WEIGHTS = "pytorch_model_face_fad2cl_260116_codesize2048_codelength512.bin"


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.activation1 = nn.ReLU()
        self.activation2 = nn.ReLU()
        self.conv1 = nn.Conv1d(channels, channels, 3, 1, dilation, dilation)
        self.conv2 = nn.Conv1d(channels, channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.activation2(self.conv1(self.activation1(x))))


class Resnet1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            *(
                ResBlock(channels, DILATION_GROWTH_RATE**depth)
                for depth in reversed(range(RESNET_DEPTH))
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class BodyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        blocks: list[nn.Module] = [
            nn.Conv1d(CODE_DIM, DECODER_WIDTH, 3, 1, 1),
            nn.ReLU(),
        ]
        for _ in range(UPSAMPLING_LAYERS):
            blocks.append(
                nn.Sequential(
                    Resnet1D(DECODER_WIDTH),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv1d(DECODER_WIDTH, DECODER_WIDTH, 3, 1, 1),
                )
            )
        for _ in range(CNN_DEPTH - UPSAMPLING_LAYERS):
            blocks.append(
                nn.Sequential(
                    Resnet1D(DECODER_WIDTH),
                    nn.Conv1d(DECODER_WIDTH, DECODER_WIDTH, 3, 1, 1),
                )
            )
        blocks += [
            nn.Conv1d(DECODER_WIDTH, DECODER_WIDTH, 3, 1, 1),
            nn.ReLU(),
            nn.Conv1d(DECODER_WIDTH, BODY_FEATURES, 3, 1, 1),
        ]
        self.model = nn.Sequential(*blocks)


class BodyCodec(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "codebooks", torch.zeros(NUM_QUANTIZERS, NUM_CODES, CODE_DIM)
        )
        self.decoder = BodyDecoder()

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Normalized body features [2 * frames, 153] at 20 fps from residual codes [frames, 4] at 10 fps."""
        # Note (Junnan Li): The infill can predict a code of another layer, which falls outside this one's codebook; looked up on the GPU it would end the process's CUDA context for every Session.
        codes = codes.clamp(0, NUM_CODES - 1)
        latent = sum(self.codebooks[q][codes[:, q]] for q in range(NUM_QUANTIZERS))
        return self.decoder.model(latent.T[None])[0].T


def load_body_codec(checkpoint: Path, device: torch.device) -> BodyCodec:
    state = torch.load(
        checkpoint / "rvqvae" / "model" / "epoch_30.pth",
        map_location="cpu",
        weights_only=True,
    )
    for name in ("model_state_dict", "model", "state_dict"):
        if name in state:
            state = state[name]
            break
        else:
            pass
    codec = BodyCodec()
    codec.decoder.load_state_dict(
        {
            name.removeprefix("decoder."): weight
            for name, weight in state.items()
            if name.startswith("decoder.")
        }
    )
    codec.codebooks.copy_(
        torch.stack(
            [
                state[f"quantizer_body.layers.{q}.codebook"]
                for q in range(NUM_QUANTIZERS)
            ]
        )
    )
    return codec.to(device).eval()


class FaceResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv1d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels, channels, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.model(x)


class AudioFeatureProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = FACE_AUDIO_FEATURES
        for _ in range(3):
            layers += [nn.Conv1d(channels, FACE_CODE_DIM, 3, 2, 1), nn.LeakyReLU(0.2)]
            channels = FACE_CODE_DIM
        self.main = nn.Sequential(*layers)


class DynamicFusionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.codebook_emf_proj = nn.Conv1d(FACE_CODE_DIM, FACE_CODE_DIM, 3, 1, 1)
        self.af_emf_proj = AudioFeatureProjection()
        self.df_factor = nn.Parameter(torch.full((1, FACE_CODE_DIM, 1), 0.5))


class FaceDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dfb = DynamicFusionBlock()
        self.main = nn.Sequential(
            FaceResBlock(FACE_CODE_DIM),
            FaceResBlock(FACE_CODE_DIM),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(FACE_CODE_DIM, FACE_CODE_DIM, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=1, mode="nearest"),
            nn.Conv1d(FACE_CODE_DIM, FACE_FEATURES, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(FACE_FEATURES, FACE_FEATURES, 3, 1, 1),
        )


class FaceQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(FACE_NUM_CODES, FACE_CODE_DIM)


class FaceCodec(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quantizer = FaceQuantizer()
        self.decoder = FaceDecoder()

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor, audio_features: torch.Tensor) -> torch.Tensor:
        """Contour and lip channels [2 * codes, 102] at 20 fps from codes [codes] and HuBERT features [1, frames at 50 fps, 768]."""
        fusion = self.decoder.dfb
        code_features = fusion.codebook_emf_proj(
            self.quantizer.embedding(codes).T[None]
        )
        audio = F.interpolate(
            audio_features.transpose(1, 2),
            size=code_features.shape[-1] * 8,
            mode="linear",
        )
        audio = fusion.af_emf_proj.main(audio)
        fused = code_features * fusion.df_factor + audio * (1 - fusion.df_factor)
        return self.decoder.main(fused)[0].T


def load_face_codec(checkpoint: Path, device: torch.device) -> FaceCodec:
    state = torch.load(
        checkpoint / "face_vqvae" / FACE_WEIGHTS, map_location="cpu", weights_only=True
    )
    codec = FaceCodec()
    codec.load_state_dict(
        {
            name: weight
            for name, weight in state.items()
            if name.startswith(("quantizer.", "decoder."))
        }
    )
    return codec.to(device).eval()


__all__ = ["BodyCodec", "FaceCodec", "load_body_codec", "load_face_codec"]
