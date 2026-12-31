# SPDX-License-Identifier: Apache-2.0
"""GLM-TTS reference encoding with an analytically solvable Whisper checkpoint."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

from sglang_omni.models.glm_tts.reference import (
    GlmTtsReference,
    resolve_speaker_checkpoint,
)


@pytest.fixture
def reference(tmp_path: Path) -> GlmTtsReference:
    directory = tmp_path / "speech_tokenizer"
    config = WhisperConfig(
        d_model=2,
        num_mel_bins=80,
        max_source_positions=4,
        encoder_attention_heads=1,
        encoder_ffn_dim=4,
        quantize_position=1,
        quantize_causal_block_size=2,
        pooling_kernel_size=2,
        quantize_vocab_size=6,
    )
    config.save_pretrained(directory)
    WhisperFeatureExtractor().save_pretrained(directory)

    # note (Haoyang Ping): Zero queries and keys make attention average the visible values, so masking one key changes the nearest code.
    positions = torch.tensor([4.0, -1.0, -1.0, -1.0])
    codes = torch.tensor([1.5, -1.5, -4 / 3, 2.0, 1.0, -2.0])
    weights = {
        "conv1.weight": torch.zeros(2, 80, 3),
        "conv1.bias": torch.zeros(2),
        "conv2.weight": torch.zeros(2, 2, 3),
        "conv2.bias": torch.zeros(2),
        "embed_positions.weight": torch.stack((positions, -positions), dim=1),
        "codebook.weight": torch.stack((codes, -codes), dim=1),
    }
    # note (Haoyang Ping): Silent Whisper bins equal -1.5, so only non-silent input shifts the nearest code.
    weights["conv1.weight"][0, 0, 1] = 1
    weights["conv1.bias"][0] = 1.5
    weights["conv2.weight"][0, 0, 1] = 20
    for name, tensor in WhisperEncoderLayer(config).state_dict().items():
        weights[f"layers.0.{name}"] = torch.zeros_like(tensor)
    weights["layers.0.self_attn_layer_norm.weight"] = torch.ones(2)
    weights["layers.0.self_attn.v_proj.weight"] = torch.eye(2)
    weights["layers.0.self_attn.out_proj.weight"] = torch.eye(2)
    save_file(
        {f"model.encoder.{name}": value for name, value in weights.items()},
        directory / "model.safetensors",
    )

    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "campplus.onnx").touch()
    with patch("onnxruntime.InferenceSession") as session:
        session.return_value.get_inputs.return_value[0].name = "features"
        session.return_value.run.return_value = [np.full((1, 192), 2, dtype=np.float32)]
        return GlmTtsReference(str(tmp_path), torch.device("cpu"))


@pytest.mark.parametrize(
    ("sample_count", "last_token", "mel_frames"), [(1280, 1, 4), (960, 2, 3)]
)
def test_block_attention_and_partial_token(
    reference: GlmTtsReference, sample_count: int, last_token: int, mel_frames: int
) -> None:
    """A padded frame contributes to pooling but cannot be a key in the final block."""
    tokens, prompt_mel, embedding = reference.encode(torch.zeros(sample_count), 16000)
    torch.testing.assert_close(tokens, torch.tensor([0, last_token]))
    torch.testing.assert_close(prompt_mel, torch.full((mel_frames, 80), 1e-5).log())
    torch.testing.assert_close(embedding, torch.full((192,), 2.0))


def test_stereo_conditioning(reference: GlmTtsReference) -> None:
    """Opposite channels cancel for acoustic conditioning but preserve first-channel speech tokens."""
    left = torch.sin(2 * torch.pi * 50 * torch.arange(1280) / 16000)
    speech_tokens, _, _ = reference.encode(left, 16000)
    silent_tokens, silent_mel, _ = reference.encode(torch.zeros_like(left), 16000)
    stereo_tokens, stereo_mel, _ = reference.encode(torch.stack((left, -left)), 16000)
    assert not torch.equal(speech_tokens, silent_tokens)
    torch.testing.assert_close(stereo_tokens, speech_tokens)
    torch.testing.assert_close(stereo_mel, silent_mel)
    speaker_inputs = reference.speaker.run.call_args.args[1]["features"]
    np.testing.assert_allclose(speaker_inputs, 0, atol=1e-5)


def test_oversized_resampling_kernel(reference: GlmTtsReference) -> None:
    """A short clip at a near-coprime rate must not trigger a large kernel allocation."""
    with pytest.raises(ValueError, match="oversized resampling kernel"):
        reference.encode(torch.zeros(48030), 16010)


def test_nonfinite_reference(reference: GlmTtsReference) -> None:
    """One invalid sample must not poison a whole prompt's speech and speaker features."""
    waveform = torch.zeros(1280)
    waveform[0] = float("nan")
    with pytest.raises(ValueError, match="finite samples"):
        reference.encode(waveform, 16000)


def test_short_reference_needs_three_speaker_frames(reference: GlmTtsReference) -> None:
    for samples in (640, 719):
        with pytest.raises(ValueError, match="45 ms"):
            reference.encode(torch.zeros(samples), 16000)
    reference.speaker.run.assert_not_called()
    reference.encode(torch.zeros(720), 16000)
    assert reference.speaker.run.call_args.args[1]["features"].shape == (1, 3, 80)


def test_nonfinite_speaker_embedding(reference: GlmTtsReference) -> None:
    reference.speaker.run.return_value = [np.full((1, 192), np.nan, dtype=np.float32)]
    with pytest.raises(ValueError, match="nonfinite reference features"):
        reference.encode(torch.zeros(1280), 16000)


@torch.inference_mode()
def test_reference_cache_isolates_requests(reference: GlmTtsReference) -> None:
    waveform = torch.zeros(1200)
    _, _, speaker = reference.encode(waveform, 16000)
    speaker.zero_()
    _, _, fresh = reference.encode(waveform.clone(), 16000)
    assert fresh.eq(2).all()
    reference.speaker.run.assert_called_once()
    reference.encode(waveform, 24000)
    reference.encode(waveform.view(2, -1), 12000)
    reference.encode(waveform + 0.1, 16000)
    assert reference.speaker.run.call_count == 4
    assert reference.service.stats()["hits"] == 1
    assert reference.service.stats()["bytes"] > 0


def test_downloaded_speaker_checkpoint_must_match(tmp_path: Path) -> None:
    checkpoint = tmp_path / "campplus.onnx"
    checkpoint.write_bytes(b"truncated")
    with patch(
        "sglang_omni.models.glm_tts.reference.hf_hub_download",
        return_value=str(checkpoint),
    ) as download:
        with pytest.raises(ValueError, match="SHA-256"):
            resolve_speaker_checkpoint(str(tmp_path))
    assert download.call_args.kwargs["filename"] == "campplus.onnx"
    assert len(download.call_args.kwargs["revision"]) == 40
