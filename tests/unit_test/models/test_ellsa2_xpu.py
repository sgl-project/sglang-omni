# SPDX-License-Identifier: Apache-2.0
"""ELLSA 2 on Intel XPU: the loaded generator's dtype, a block's codes and frames, and generation through the Session hooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.ellsa2.fbank import NUM_MEL_BINS, LogMelFilterbank
from sglang_omni.models.ellsa2.formats import FEATURES_PER_FRAME
from sglang_omni.models.ellsa2.generator import (
    BLOCK_SAMPLES,
    BLOCK_STEPS,
    MAX_HISTORY_BLOCKS,
    NUM_CODEBOOKS,
    RETAINED_BLOCKS,
    PromptTokens,
)
from sglang_omni.models.ellsa2.loading import (
    BACKBONE_PREFIX,
    MotionModels,
    load_generator,
)
from sglang_omni.models.ellsa2.motion import MotionDecoder, Normalization
from sglang_omni.models.ellsa2.rvq import CODEBOOK_SIZE, FRAMES_PER_CODE
from sglang_omni.models.ellsa2.session import MotionHooks, MotionSession
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from tests.unit_test.fixtures.accelerator import require_device_streams
from tests.unit_test.fixtures.ellsa2 import (
    tiny_backbone_config,
    tiny_encoder_config,
    tiny_generator,
    tiny_tokenizers,
)

FEATURE_FRAMES_PER_BLOCK = 80
STYLE_STEPS = 12
BFLOAT16_DEVICE_TYPES = ("cuda", "xpu")


def write_tiny_generator(directory: Path) -> None:
    generator = tiny_generator()
    tiny_backbone_config().save_pretrained(directory)
    save_file(
        {
            (
                BACKBONE_PREFIX + name.removeprefix("backbone.")
                if name.startswith("backbone.")
                else name
            ): tensor
            for name, tensor in generator.state_dict().items()
        },
        directory / "model.safetensors",
    )


def tiny_motion_models(
    directory: Path, device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> MotionModels:
    write_tiny_generator(directory)
    monkeypatch.setattr(
        "sglang_omni.models.ellsa2.loading.encoder_config", tiny_encoder_config
    )
    generator, _ = load_generator(directory, device, "sdpa")
    tokenizers = tiny_tokenizers()
    for model in (tokenizers.upper, tokenizers.hands, tokenizers.flame):
        model.to(device)
    return MotionModels(
        generator=generator,
        prompt=PromptTokens(
            head=torch.tensor([1, 2, 3], device=device), audio_start=4, audio_end=5
        ),
        tokenizers=tokenizers,
        normalization=Normalization.release(),
        style=torch.randint(
            0, CODEBOOK_SIZE, (STYLE_STEPS, NUM_CODEBOOKS), device=device
        ),
        filterbank=LogMelFilterbank(),
        device=device,
    )


@pytest.mark.accelerator
def test_the_loaded_generator_runs_a_block_in_bfloat16_on_the_accelerator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    device = require_device_streams()
    if device.type not in BFLOAT16_DEVICE_TYPES:
        pytest.skip(f"the generator stays in float32 on {device.type}")
    else:
        pass
    generator = tiny_motion_models(tmp_path, device, monkeypatch).generator
    assert {weight.dtype for weight in generator.parameters()} == {torch.bfloat16}
    assert {weight.device for weight in generator.parameters()} == {device}
    assert generator.backbone.rotary_emb.inv_freq.dtype == torch.float32
    features = torch.randn(1, 2 * FEATURE_FRAMES_PER_BLOCK, NUM_MEL_BINS, device=device)
    codes = generator.generate_block(
        PromptTokens(
            head=torch.tensor([1, 2, 3], device=device), audio_start=4, audio_end=5
        ),
        features,
        features,
        torch.randint(
            0,
            CODEBOOK_SIZE,
            (STYLE_STEPS + BLOCK_STEPS, NUM_CODEBOOKS),
            device=device,
        ),
        STYLE_STEPS,
        2,
    )
    assert codes.device == device
    assert codes.shape == (BLOCK_STEPS, NUM_CODEBOOKS)
    assert 0 <= int(codes.min()) and int(codes.max()) < CODEBOOK_SIZE


@pytest.mark.accelerator
def test_the_motion_decoders_give_the_cpu_frames_on_the_accelerator():
    device = require_device_streams()
    tokenizers = tiny_tokenizers()
    normalization = Normalization.release()
    blocks = torch.randint(0, CODEBOOK_SIZE, (3, BLOCK_STEPS, NUM_CODEBOOKS))
    cpu_decoder = MotionDecoder(tokenizers, normalization)
    cpu_rows = [cpu_decoder.decode(codes) for codes in blocks]
    for model in (tokenizers.upper, tokenizers.hands, tokenizers.flame):
        model.to(device)
    device_decoder = MotionDecoder(tokenizers, normalization)
    for codes, expected in zip(blocks, cpu_rows):
        rows = device_decoder.decode(codes.to(device))
        assert rows.shape == (BLOCK_STEPS * FRAMES_PER_CODE, FEATURES_PER_FRAME)
        assert np.allclose(rows, expected, atol=1e-3)


@pytest.mark.accelerator
def test_the_hooks_generate_a_session_past_history_rollover_under_inference_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    device = require_device_streams()
    noise = np.random.default_rng(0)
    models = tiny_motion_models(tmp_path, device, monkeypatch)
    hooks = MotionHooks(models, SESSION_INPUT_SAMPLE_RATE_HZ)
    session = MotionSession(decoder=models.new_decoder())
    retained = []
    for _ in range(MAX_HISTORY_BLOCKS + 2):
        rows = hooks.generate(
            session,
            noise.standard_normal(BLOCK_SAMPLES, dtype=np.float32),
            noise.standard_normal(BLOCK_SAMPLES, dtype=np.float32),
        )
        assert session.history[-1].codes.is_inference()
        assert session.decoder.upper.history.is_inference()
        assert rows.shape == (BLOCK_STEPS * FRAMES_PER_CODE, FEATURES_PER_FRAME)
        retained.append(len(session.history))
    assert max(retained) == MAX_HISTORY_BLOCKS
    assert retained[-1] == RETAINED_BLOCKS + 2
