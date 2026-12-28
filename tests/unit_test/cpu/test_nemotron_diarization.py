# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the Nemotron 3 Sortformer pipeline."""


import pytest
import torch

from sglang_omni.models.nemotron_diarization.backend import PROFILES
from sglang_omni.models.nemotron_diarization.model import (
    NemotronDiarizationModel,
    RotaryEmbedding,
    TransformerEncoder,
)

SAMPLE_RATE = 16000


def seeded_model() -> NemotronDiarizationModel:
    with torch.device("meta"):
        model = NemotronDiarizationModel(profile=PROFILES["low_latency"])
    model.encoder.layers = model.encoder.layers[:1]
    model.to_empty(device="cpu")
    model.encoder.pos_enc = RotaryEmbedding(sum(PROFILES["low_latency"][:4]))
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.05, generator=generator)
        featurizer = model.preprocessor.featurizer
        featurizer.window.copy_(torch.hann_window(400, periodic=False))
        featurizer.fb.uniform_(generator=generator)
    return model.eval()


def test_cpu_rotary_matches_complex_rotation() -> None:
    rotary = RotaryEmbedding(16)
    generator = torch.Generator().manual_seed(1)
    query, key = torch.randn(2, 1, 8, 12, 64, generator=generator)
    angles = torch.outer(torch.arange(12.0), 10000 ** (-torch.arange(0, 64, 2) / 64))
    rotation = torch.polar(torch.ones_like(angles), angles)
    for value, actual in zip((query, key), rotary(query, key)):
        rotated = torch.complex(value[..., :32], value[..., 32:]) * rotation
        torch.testing.assert_close(
            actual, torch.cat([rotated.real, rotated.imag], dim=-1), rtol=0, atol=2e-6
        )


@pytest.mark.parametrize("frame_count, valid_length", [(9, 5), (200, 131)])
def test_cpu_encoder_output_ignores_padded_frames(
    frame_count: int, valid_length: int
) -> None:
    encoder: TransformerEncoder = seeded_model().encoder
    generator = torch.Generator().manual_seed(2)
    embeddings = torch.randn(1, frame_count, 512, generator=generator)
    with torch.inference_mode():
        padded = encoder(embeddings, valid_length)[:, :valid_length]
        unpadded = encoder(embeddings[:, :valid_length], valid_length)
    torch.testing.assert_close(padded, unpadded, rtol=0, atol=1e-5)
