# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch

from sglang_omni.models.minicpm_o.components.token2wav.conformer import (
    UpsampleConformerEncoderV2,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import DiT
from sglang_omni.models.minicpm_o.components.token2wav.flow import (
    CausalConditionalCFM,
    CausalMaskedDiffWithXvec,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    MEL_CACHE_FRAMES,
    SAMPLES_PER_MEL_FRAME,
    Token2Wav,
)

MEL_CHANNELS = 8
# note (Junnan Li): The silence token that pads every stream is id 4218, so the vocabulary keeps the checkpoint's size.
VOCABULARY_SIZE = 6561
SPEAKER_DIMENSION = 4
PROMPT_TOKENS = 8
UP_RATE = 2
N_TIMESTEPS = 3
WINDOW_TOKENS = 28


def tiny_flow() -> CausalMaskedDiffWithXvec:
    torch.manual_seed(0)
    encoder = UpsampleConformerEncoderV2(
        input_size=16,
        output_size=16,
        num_blocks=1,
        num_up_blocks=1,
        up_stride=UP_RATE,
        attention_heads=2,
        linear_units=32,
        dropout_rate=0.0,
        positional_dropout_rate=0.0,
        attention_dropout_rate=0.0,
    )
    estimator = DiT(
        in_channels=4 * MEL_CHANNELS,
        out_channels=MEL_CHANNELS,
        depth=2,
        num_heads=2,
        head_dim=8,
        hidden_size=16,
    )
    for parameter in estimator.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    flow = CausalMaskedDiffWithXvec(
        encoder,
        CausalConditionalCFM(estimator),
        input_size=16,
        output_size=MEL_CHANNELS,
        spk_embed_dim=SPEAKER_DIMENSION,
        vocab_size=VOCABULARY_SIZE,
    )
    return flow.eval()


def random_token_ids(length: int, seed: int) -> torch.Tensor:
    return torch.randint(
        0, VOCABULARY_SIZE, (1, length), generator=torch.Generator().manual_seed(seed)
    )


def speaker_embedding(seed: int) -> torch.Tensor:
    return torch.randn(
        1, SPEAKER_DIMENSION, generator=torch.Generator().manual_seed(seed)
    )


def prompt_mel(seed: int) -> torch.Tensor:
    return torch.randn(
        1,
        PROMPT_TOKENS * UP_RATE,
        MEL_CHANNELS,
        generator=torch.Generator().manual_seed(seed),
    )


class MelEnvelopeVocoder(torch.nn.Module):
    """Deterministic stand-in for HiFT, which draws fresh noise on every call."""

    def forward(
        self, mel: torch.Tensor, source: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        speech = torch.tanh(mel.mean(dim=1)).repeat_interleave(
            SAMPLES_PER_MEL_FRAME, dim=1
        )
        return speech, speech[:, None, :]


def tiny_token2wav() -> Token2Wav:
    token2wav = Token2Wav.__new__(Token2Wav)
    torch.nn.Module.__init__(token2wav)
    token2wav.device = torch.device("cpu")
    token2wav.dtype = torch.float32
    token2wav.n_timesteps = N_TIMESTEPS
    token2wav.flow = tiny_flow()
    token2wav.hift = MelEnvelopeVocoder()
    token2wav.mel_cache_len = MEL_CACHE_FRAMES
    token2wav.source_cache_len = MEL_CACHE_FRAMES * SAMPLES_PER_MEL_FRAME
    token2wav.speech_window = torch.from_numpy(
        np.hamming(2 * token2wav.source_cache_len)
    )
    return token2wav
