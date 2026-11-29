# SPDX-License-Identifier: Apache-2.0
"""The causal D2 mel frontend emits frames that later audio and chunking cannot change."""

import pytest
import torch
from transformers import WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)

from sglang_omni.models.qwen3_omni_d2.components.audio_encoder import (
    MEL_FRAMES_PER_TOKEN,
    CausalLogMel,
    Qwen3OmniD2AudioEncoder,
)
from sglang_omni.models.qwen3_omni_d2.runtime import inference_scope

SAMPLE_RATE_HZ = 16_000
INTERVAL_SAMPLES = 1_280
# note (cuzmi): With a private memory pool per startup history length, this tower reserved 206 MiB on an H100.
STARTUP_GRAPHS_RESERVED_LIMIT_BYTES = 32 * 2**20


def frontend() -> CausalLogMel:
    extractor = WhisperFeatureExtractor(feature_size=128, sampling_rate=SAMPLE_RATE_HZ)
    return CausalLogMel(
        torch.from_numpy(extractor.mel_filters).float(),
        extractor.n_fft,
        extractor.hop_length,
    )


def test_frames_do_not_depend_on_chunking_or_later_audio() -> None:
    silence = torch.zeros(2 * INTERVAL_SAMPLES)
    speech = torch.randn(
        4 * INTERVAL_SAMPLES, generator=torch.Generator().manual_seed(0)
    )
    whole = frontend().push(torch.cat((silence, speech)))
    chunked = frontend()
    early = chunked.push(silence)
    pieces = [early]
    for start, end in ((0, 1000), (1000, 3333), (3333, speech.numel())):
        pieces.append(chunked.push(speech[start:end]))
    assert whole.shape == (128, 6 * INTERVAL_SAMPLES // 160)
    torch.testing.assert_close(torch.cat(pieces, dim=1), whole, rtol=0, atol=1e-5)
    frames = early.shape[1]
    torch.testing.assert_close(whole[:, :frames], early, rtol=0, atol=0)
    # An utterance-wide floor would lift the silent frames to within 8 log units of the speech peak.
    assert whole[:, :frames].max() < whole[:, frames:].max() - 8.0 / 4.0


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA encoder graphs")
@torch.no_grad()
def test_startup_graphs_match_eager_history_and_replay_after_reset() -> None:
    config = Qwen3OmniMoeAudioEncoderConfig(
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=128,
        output_dim=64,
        downsample_hidden_size=16,
        max_source_positions=128,
    )
    tower = Qwen3OmniMoeAudioEncoder(config).cuda().bfloat16().eval()
    extractor = WhisperFeatureExtractor(feature_size=128)
    mel_filters = torch.from_numpy(extractor.mel_filters).float()
    with inference_scope(torch.device("cuda")):
        captured = Qwen3OmniD2AudioEncoder(
            tower, mel_filters, extractor.n_fft, extractor.hop_length
        )
        eager = Qwen3OmniD2AudioEncoder(
            tower, mel_filters, extractor.n_fft, extractor.hop_length
        )

        def eager_frame(waveform: torch.Tensor) -> torch.Tensor:
            mel = eager.log_mel.push(waveform)
            eager.window[:, :-MEL_FRAMES_PER_TOKEN].copy_(
                eager.window[:, MEL_FRAMES_PER_TOKEN:].clone()
            )
            eager.window[:, -MEL_FRAMES_PER_TOKEN:].copy_(mel)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = eager.forward(eager.past_tokens)
            eager.past_tokens = min(eager.past_tokens + 1, eager.past_token_limit)
            return output

        random = torch.Generator().manual_seed(17)
        reserved_before_bytes = torch.cuda.memory_reserved()
        for _ in range(captured.past_token_limit + 3):
            waveform = torch.randn(INTERVAL_SAMPLES, generator=random)
            torch.testing.assert_close(
                captured.push(waveform), eager_frame(waveform), rtol=0, atol=0
            )
        reserved_growth_bytes = torch.cuda.memory_reserved() - reserved_before_bytes
        assert (
            reserved_growth_bytes < STARTUP_GRAPHS_RESERVED_LIMIT_BYTES
        ), f"startup graphs reserved {reserved_growth_bytes / 2**20:.1f} MiB"
        captured.reset()
        eager.reset()
        for _ in range(6):
            waveform = torch.randn(INTERVAL_SAMPLES, generator=random)
            torch.testing.assert_close(
                captured.push(waveform), eager_frame(waveform), rtol=0, atol=0
            )
