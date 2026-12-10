# SPDX-License-Identifier: Apache-2.0
"""Tiny Cohere ASR v2 configs and model builders shared by its unit tests."""

from __future__ import annotations

from unittest import mock

from sglang.srt.runtime_context import get_context
from torch import nn

from sglang_omni.models.cohere_asr_v2 import sglang_model
from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2Config,
    CohereAsrV2DecoderConfig,
    CohereAsrV2EncoderConfig,
)
from sglang_omni.models.cohere_asr_v2.encoder import CohereAsrV2Encoder

TINY_VOCAB_SIZE = 64


def tiny_config() -> CohereAsrV2Config:
    """Same layer types as the checkpoint, small enough to build on a CPU."""
    return CohereAsrV2Config(
        encoder_config=CohereAsrV2EncoderConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            conv_kernel_size=3,
            subsampling_conv_channels=8,
            num_mel_bins=16,
        ),
        decoder_config=CohereAsrV2DecoderConfig(
            vocab_size=TINY_VOCAB_SIZE,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            encoder_hidden_size=32,
        ),
        vocab_size=TINY_VOCAB_SIZE,
    )


def tiny_audio_model() -> sglang_model.CohereAsrV2ForConditionalGeneration:
    """The model class with only its encoder and projector, which run on any device."""
    config = tiny_config()
    model = sglang_model.CohereAsrV2ForConditionalGeneration.__new__(
        sglang_model.CohereAsrV2ForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.config = config
    model.encoder = CohereAsrV2Encoder(config.encoder_config)
    model.encoder_bridge = nn.Linear(
        config.encoder_config.hidden_size,
        config.decoder_config.hidden_size,
        bias=False,
    )
    model.encoder_graph_runner = None
    model.mel_frontend = None
    model.resampler = None
    return model.eval()


def tiny_model() -> sglang_model.CohereAsrV2ForConditionalGeneration:
    """The full model for weight-loading checks.

    Rotary tables are buffers outside the checkpoint, and a host without an
    accelerator cannot build SGLang's rope kernels, so a parameterless stand-in
    takes their place.
    """
    with (
        get_context().override_server_args(),
        mock.patch.object(
            sglang_model, "get_rope", lambda *args, **kwargs: nn.Identity()
        ),
    ):
        return sglang_model.CohereAsrV2ForConditionalGeneration(tiny_config()).eval()
