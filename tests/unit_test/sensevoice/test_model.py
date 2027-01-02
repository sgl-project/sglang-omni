# SPDX-License-Identifier: Apache-2.0
"""Small, checkpoint-free tests of acoustic features, weight mapping and CTC."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torchaudio.compliance.kaldi import fbank

from sglang_omni.models.sensevoice.frontend import (
    acoustic_features,
    load_cmvn,
    stack_frames,
)
from sglang_omni.models.sensevoice.model import (
    SenseVoiceSmall,
    Utterance,
    collapse_ctc,
    convert_weights,
)
from sglang_omni.modules.sanm import SANMEncoder


@pytest.mark.parametrize("count", [1, 2, 6, 7, 8, 12, 13, 17])
def test_stack_frames_repeats_edges(count: int) -> None:
    rows = torch.arange(count * 80, dtype=torch.float32).reshape(count, 80)
    indices = torch.arange(0, count, 6)[:, None] + torch.arange(-3, 4)
    expected = rows[indices.clamp(0, count - 1)].flatten(1)
    assert torch.equal(stack_frames(rows), expected)


def test_frontend_matches_kaldi_and_applies_shift_before_scale(tmp_path: Path) -> None:
    path = tmp_path / "am.mvn"
    path.write_text(
        "<LearnRateCoef> 0 [ "
        + "-1 " * 560
        + "]\n<LearnRateCoef> 0 [ "
        + "3 " * 560
        + "]\n"
    )
    waveform = torch.sin(torch.arange(16000) * 0.2)
    frames = fbank(waveform[None] * 32768, num_mel_bins=80, window_type="hamming")
    actual = acoustic_features(waveform, load_cmvn(path), 0.0)
    assert torch.equal(actual, (stack_frames(frames) - 1) * 3)
    path.write_text("<LearnRateCoef> 0 [ 1 ]\n")
    with pytest.raises(ValueError, match="560"):
        load_cmvn(path)


def test_only_digital_silence_bypasses_encoder() -> None:
    cmvn = torch.zeros(560), torch.ones(560)
    assert acoustic_features(torch.zeros(400), cmvn, 1.0) is None
    quiet = torch.zeros(400)
    quiet[1] = 1e-8
    assert acoustic_features(quiet, cmvn, 0.0).shape == (1, 560)
    for invalid in (
        torch.zeros(399),
        torch.full((400,), torch.nan),
        torch.full((400,), 1e37),
    ):
        with pytest.raises(ValueError):
            acoustic_features(invalid, cmvn, 0.0)


def test_two_encoder_stacks_and_norms_keep_their_offsets() -> None:
    qkv = torch.arange(24).view(6, 4)
    vector = torch.ones(2)
    weights = convert_weights(
        {
            "encoder.encoders0.0.self_attn.linear_q_k_v.weight": qkv,
            "encoder.encoders.48.norm1.weight": vector,
            "encoder.tp_encoders.0.self_attn.fsmn_block.weight": vector,
            "encoder.after_norm.bias": vector,
            "encoder.tp_norm.weight": vector,
            "ctc.ctc_lo.bias": vector,
        }
    )
    for name, expected in zip(("q", "k", "v"), qkv.chunk(3), strict=True):
        assert torch.equal(
            weights[f"encoder.layers.0.self_attn.{name}_proj.weight"], expected
        )
    assert weights["encoder.layers.49.input_layernorm.weight"] is vector
    assert weights["encoder.layers.49.final_layernorm.bias"] is vector
    assert weights["encoder.layers.50.self_attn.fsmn.conv.weight"] is vector
    assert weights["encoder.layers.69.final_layernorm.weight"] is vector
    assert weights["ctc.bias"] is vector


def test_ctc_blank_separates_repeats() -> None:
    assert collapse_ctc([0, 4, 4, 0, 4, 5, 5, 0]) == [4, 4, 5]
    assert collapse_ctc([0, 0]) == []


def test_padded_mixed_language_batch_matches_serial_in_both_orders() -> None:
    with torch.device("meta"):
        model = SenseVoiceSmall()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model.embed = nn.Embedding(16, 12)
        model.encoder = SANMEncoder(
            input_size=12,
            output_size=8,
            num_blocks=2,
            tp_blocks=1,
            linear_units=16,
            attention_heads=2,
            kernel_size=3,
        )
        model.ctc = nn.Linear(8, 20)
        model.eval()
        first = Utterance(torch.randn(7, 12), "yue", True)
        second = Utterance(torch.randn(1, 12), "ko", False)
    assert first.query_ids() == [7, 1, 2, 14]
    assert second.query_ids() == [12, 1, 2, 15]
    serial = model([first]) + model([second])
    assert [len(row) for row in serial] == [11, 5]
    for layer in model.encoder.layers:
        layer.self_attn.stack_qkv()
    assert model([first, second]) == serial
    assert model([second, first]) == serial[::-1]

    long_clip = Utterance(first.features.repeat(68, 1), "zh", True)
    skewed = [first, long_clip, second, first]
    assert model(skewed) == [model([row])[0] for row in skewed]
